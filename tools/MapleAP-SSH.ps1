#Requires -Version 5.1
# Dedicated Windows OpenSSH for read-only MapleAP MCP calls.
# No global authorized_keys, registry shell change, password or unrestricted command.
[CmdletBinding()]
param([ValidateSet('Install','Remove','Validate')][string]$Action='Validate')
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
# Use Windows PowerShell's inbox management modules for this process only.
$env:PSModulePath = Join-Path $PSHOME 'Modules'
$script:OpenSSH = Join-Path ([Environment]::SystemDirectory) 'OpenSSH'
$script:DataRoot = [Environment]::GetFolderPath('CommonApplicationData')
$script:Directory = Join-Path $DataRoot 'MapleAP-SSH'
$script:SshRoot = Join-Path $DataRoot 'ssh'
$script:Config = Join-Path $SshRoot 'sshd_config'
$script:Standard = 'OpenSSH-Server-In-TCP'
$script:Firewall = 'MapleAP-Readonly-SSH-In'
$script:Observer = 'MapleAP-MCP-SSH.exe'
$script:Utf8 = [Text.UTF8Encoding]::new($false)

function Assert-MapleCondition($Condition, [string]$Reason) {
    if (-not $Condition) { throw $Reason }
}
function Test-MapleAddress([string]$Value) {
    $address = $null
    if (-not [Net.IPAddress]::TryParse($Value, [ref]$address)) { return $false }
    return ($address.ToString() -ceq $Value -and $Value -match '^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.)')
}
function Assert-MaplePlain([string]$Path) {
    if (Test-Path -LiteralPath $Path) {
        $attrs = (Get-Item -Force -LiteralPath $Path).Attributes
        Assert-MapleCondition (-not ($attrs -band [IO.FileAttributes]::ReparsePoint)) "拒绝使用链接或联接目录 $Path"
    }
}
function Set-MapleAdminAccess([string]$Path) {
    Assert-MaplePlain $Path
    $entry = Get-Item -Force -LiteralPath $Path
    $inherit = [Security.AccessControl.InheritanceFlags]::None
    if ($entry.PSIsContainer) {
        $acl = [Security.AccessControl.DirectorySecurity]::new()
        $inherit = [Security.AccessControl.InheritanceFlags]'ContainerInherit,ObjectInherit'
    } else {
        $acl = [Security.AccessControl.FileSecurity]::new()
    }
    $acl.SetAccessRuleProtection($true,$false)
    $acl.SetOwner([Security.Principal.SecurityIdentifier]::new('S-1-5-32-544'))
    foreach ($sid in @('S-1-5-18','S-1-5-32-544')) {
        $principal = [Security.Principal.SecurityIdentifier]::new($sid)
        $rule = [Security.AccessControl.FileSystemAccessRule]::new($principal,'FullControl',$inherit,'None','Allow')
        $acl.AddAccessRule($rule)
    }
    Set-Acl -LiteralPath $Path -AclObject $acl
}
function Write-MapleText([string]$Path, [string]$Text) {
    Assert-MaplePlain $Path
    [IO.File]::WriteAllText($Path,$Text,$script:Utf8)
}
function Get-MapleHash([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}
function Get-MapleDirectives([string]$Path) {
    return ((Get-Content -LiteralPath $Path -Encoding UTF8 | ForEach-Object {
        $line = (($_ -split '#',2)[0].Trim() -replace '\s+',' ')
        if ($line) { $line }
    }) -join "|")
}
function Read-MaplePublic([string]$Key) {
    $keyMatch = [regex]::Match($Key.Trim(), '^ssh-ed25519 (AAAAC3NzaC1lZDI1NTE5AAAAI[A-Za-z0-9+/]{43})(?: [^\r\n]*)?$')
    Assert-MapleCondition $keyMatch.Success '需要独立的 Ed25519 公钥。'
    Assert-MapleCondition ([Convert]::FromBase64String($keyMatch.Groups[1].Value).Length -eq 51) '公钥无效。'
    return ('ssh-ed25519 ' + $keyMatch.Groups[1].Value)
}
function New-MapleConfig([string]$Target,[string]$Reader,[string]$Account,[string]$Base) {
    Assert-MapleCondition ((Test-MapleAddress $Target) -and (Test-MapleAddress $Reader) -and $Target -ne $Reader) '配对地址无效。'
    Assert-MapleCondition ($Account -match '^[\p{L}\p{Nd}_.-][\p{L}\p{Nd}_. -]{0,63}$') '登录名需要单独核对。'
    $path = $Base.Replace('\','/')
    Assert-MapleCondition ($path -match '^[a-z]:/[a-z0-9_.-]+/MapleAP-SSH$') '此系统的程序数据路径需要单独核对。'
    return @"
# MapleAP-SSH / 1. Only the paired account and address may start the observer.
AddressFamily inet
ListenAddress $Target
Port 22
HostKey $path/host_ed25519
AuthorizedKeysFile $path/authorized_keys
AllowUsers "$Account@$Reader"
AuthenticationMethods publickey
PubkeyAuthentication yes
PasswordAuthentication no
PermitEmptyPasswords no
ForceCommand $path/$Observer
PermitTTY no
DisableForwarding yes
AllowAgentForwarding no
AllowTcpForwarding no
MaxSessions 1
MaxAuthTries 3
LoginGraceTime 30
ClientAliveInterval 30
ClientAliveCountMax 2

"@
}
function Test-MapleEffective([string]$File,[string]$Target,[string]$Reader,[string]$Account,[string]$Base) {
    $server = Join-Path $OpenSSH 'sshd.exe'
    & $server -t -f $File
    Assert-MapleCondition ($LASTEXITCODE -eq 0) 'Windows OpenSSH 拒绝此配置。'
    $result = @(& $server -T -f $File)
    Assert-MapleCondition ($LASTEXITCODE -eq 0) '无法核实 SSH 实际配置。'
    $path = $Base.Replace('\','/')
    $requirements = @("listenaddress ${Target}:22","allowusers $Account@$Reader",
        "authorizedkeysfile $path/authorized_keys","forcecommand $path/$Observer",
        'permittty no','passwordauthentication no','pubkeyauthentication yes',
        'authenticationmethods publickey','disableforwarding yes','allowtcpforwarding no','allowagentforwarding no')
    foreach ($expect in $requirements) {
        Assert-MapleCondition ($result -contains $expect) "SSH 配置检查未通过 $expect"
    }
    foreach ($setting in @('allowusers','listenaddress','authorizedkeysfile','forcecommand')) {
        Assert-MapleCondition (@($result | Where-Object { $_.StartsWith("$setting ") }).Count -eq 1) "存在多条 $setting"
    }
    Assert-MapleCondition (@($result | Where-Object { $_.StartsWith('subsystem ') }).Count -eq 0) '不应启用文件传输子系统。'
}
function Get-MapleStatePath([string]$Name) { return Join-Path $script:Directory $Name }
function Restore-MapleService($State) {
    $service = Get-Service -Name sshd -ErrorAction SilentlyContinue
    if ($service -and $service.Status -ne 'Stopped') { Stop-Service -Name sshd -ErrorAction Stop }
    $rule = Get-NetFirewallRule -Name $Firewall -ErrorAction SilentlyContinue
    if ($rule) { Remove-NetFirewallRule -Name $Firewall }
    if ($State.HadConfig) {
        $old = Get-MapleStatePath 'original.config'
        if (Test-Path -LiteralPath $old) {
            Assert-MaplePlain $Config
            [IO.File]::WriteAllBytes($Config,[IO.File]::ReadAllBytes($old))
        }
    } elseif (Test-Path -LiteralPath $Config) {
        Assert-MaplePlain $Config
        if ((Get-Content -LiteralPath $Config -First 1) -like '# MapleAP-SSH / 1.*') { Remove-Item -LiteralPath $Config }
    }
    if ($service) { Set-Service -Name sshd -StartupType $State.Startup }
    if ($State.StandardEnabled) { Enable-NetFirewallRule -Name $Standard }
    foreach ($name in @('host_ed25519.pub','host_ed25519','authorized_keys','source.json',$Observer,'original.config','stage.config','state.json')) {
        $item = Get-MapleStatePath $name
        if ([IO.File]::Exists($item)) { Remove-Item -LiteralPath $item -Force }
    }
    if (@(Get-ChildItem -LiteralPath $Directory -Force).Count -eq 0) { [IO.Directory]::Delete($Directory,$false) }
    Write-Host '已还原原有 SSH 设置。系统自带的 OpenSSH 可选组件保留。'
}

function Write-MapleReceipt($State) {
    $publicFile = Get-MapleStatePath 'host_ed25519.pub'
    $public = Read-MaplePublic ([IO.File]::ReadAllText($publicFile))
    $receipt = [ordered]@{
        schema=1; host=$State.Target; reader=$State.Reader; port=22; account=$State.Account
        host_key=$public; observer_sha256=$State.ObserverHash; client_key=$State.ClientKey
    }
    $out = Join-Path $PSScriptRoot 'MapleAP-SSH-Ready.json'
    Write-MapleText $out ($receipt | ConvertTo-Json)
    Write-Host "就绪。请把以下连接回执发给本机 Codex，文件内仅有地址、登录名、公钥和程序校验值。"
    Write-Host $out
    Write-Host ($receipt | ConvertTo-Json -Compress)
}
function Find-MapleRuntime($Identity) {
    $candidates = @()
    $otherUser = $false
    foreach ($process in @(Get-CimInstance -ClassName Win32_Process -Filter "Name='MSAP.exe'")) {
        if (-not $process) { continue }
        $owner = Invoke-CimMethod -InputObject $process -MethodName GetOwnerSid
        if ($owner.Sid -ne $Identity.User.Value) { $otherUser = $true; continue }
        if ($process.ExecutablePath) { $candidates += Split-Path -Parent $process.ExecutablePath }
    }
    Assert-MapleCondition (-not $otherUser -or $candidates.Count -gt 0) '正在运行 MapleAP 的 Windows 账号与当前不同，请核实安装账号。'
    $candidates = @($candidates | Select-Object -Unique)
    if ($candidates.Count -eq 1) { return $candidates[0] }
    foreach ($dir in @($PSScriptRoot,(Split-Path -Parent $PSScriptRoot))) {
        if (Test-Path -LiteralPath (Join-Path $dir 'MSAP.exe') -PathType Leaf) { return $dir }
    }
    return $null
}
function Update-MapleObserver($Prior, $Pair, [string]$Exe, [string]$Runtime) {
    # The service, firewall, public keys and host identity stay untouched.
    $stateFile = Get-MapleStatePath 'state.json'
    $sourceFile = Get-MapleStatePath 'source.json'
    $program = Get-MapleStatePath $Observer
    foreach ($path in @($sourceFile,$stateFile,$program)) { Assert-MaplePlain $path }
    $source = Get-Content -LiteralPath $sourceFile -Encoding UTF8 -Raw | ConvertFrom-Json
    Assert-MapleCondition ($source.schema -eq 1 -and $Prior.Schema -eq 1) '原安装版本无法直接升级。'
    $changeProgram = $Prior.ObserverHash -cne $Pair.observer_sha256
    $changeRoot = $Runtime -and $Runtime -ne $source.root
    if (-not ($changeProgram -or $changeRoot)) { return }
    Write-Host '已找到本机原有配对。仅更新 MapleAP 只读诊断程序和日志来源。保留 SSH 服务、主机身份与防火墙。'
    Write-Host '新版本仅在游戏端主动授权后，可读取小地图或完整游戏画面。完整画面可能含聊天。默认关闭。'
    if ($changeRoot) { Write-Host "新日志来源 $Runtime" }
    if ((Read-Host '输入 Y 确认升级，直接回车取消') -ne 'y') { throw '升级已取消，原设置未改变。' }
    $files = @()
    if ($changeProgram) { $files += $program }
    if ($changeRoot) { $files += $sourceFile }
    $files += $stateFile
    foreach ($item in $files) {
        Assert-MapleCondition (-not (Test-Path -LiteralPath "$item.new") -and -not (Test-Path -LiteralPath "$item.old")) '存在上次升级的暂存文件，请先核对。'
    }
    $completed = @()
    $oldHash = $Prior.ObserverHash
    try {
        if ($changeProgram) {
            [IO.File]::Copy($Exe,"$program.new",$false)
            Assert-MapleCondition ((Get-MapleHash "$program.new") -ceq $Pair.observer_sha256) '升级副本校验不符。'
        }
        if ($changeRoot) {
            $source.root = $Runtime
            Write-MapleText "$sourceFile.new" ($source | ConvertTo-Json)
        }
        $Prior.ObserverHash = $Pair.observer_sha256
        Write-MapleText "$stateFile.new" ($Prior | ConvertTo-Json)
        foreach ($item in $files) {
            Set-MapleAdminAccess "$item.new"
            [IO.File]::Replace("$item.new",$item,"$item.old")
            $completed = @($item) + $completed
        }
        Assert-MapleCondition ((Get-MapleHash $program) -ceq $Pair.observer_sha256) '更新后程序校验不符。'
    } catch {
        $failure = $_
        $Prior.ObserverHash = $oldHash
        foreach ($item in $completed) {
            [IO.File]::Replace("$item.old",$item,"$item.failed")
            Remove-Item -LiteralPath "$item.failed" -Force
        }
        throw $failure
    } finally {
        foreach ($item in $files) {
            if ([IO.File]::Exists("$item.new")) { Remove-Item -LiteralPath "$item.new" -Force }
        }
    }
    foreach ($item in $completed) { Remove-Item -LiteralPath "$item.old" -Force }
    Write-Host '升级完成。新建的诊断连接将使用新版本，无需重新配对。'
}

function Install-MapleService($Pair) {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = [Security.Principal.WindowsPrincipal]::new($identity)
    Assert-MapleCondition $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator) '请右键选择以管理员身份运行。'
    Assert-MapleCondition ([Environment]::Is64BitProcess) '请使用 64 位 Windows PowerShell。'
    $local = Get-LocalUser -SID $identity.User -ErrorAction Stop
    Assert-MapleCondition $local.Enabled '需要运行 MapleAP 的本地 Windows 账号。'
    $account = $local.Name.ToLowerInvariant()
    $target = $Pair.host
    $reader = $Pair.reader
    $key = Read-MaplePublic $Pair.public_key
    $text = New-MapleConfig $target $reader $account $Directory
    $exe = Join-Path $PSScriptRoot $Observer
    Assert-MaplePlain $exe
    Assert-MapleCondition ((Get-MapleHash $exe) -ceq $Pair.observer_sha256) '诊断程序校验不符。'
    $adapter = @(Get-NetIPAddress -AddressFamily IPv4 -IPAddress $target -ErrorAction SilentlyContinue)
    Assert-MapleCondition ($adapter.Count -eq 1 -and $adapter[0].AddressState -eq 'Preferred') "本机未使用指定地址 $target，请检查电脑和局域网地址。"
    $runtime = Find-MapleRuntime $identity
    if ($runtime) {
        Assert-MapleCondition ($runtime -match '^[a-z]:\\') '请在本地磁盘上的程序目录运行。'
    }
    foreach ($p in @($DataRoot,$SshRoot,$Directory,$Config)) { Assert-MaplePlain $p }
    $stateFile = Get-MapleStatePath 'state.json'
    if (Test-Path -LiteralPath $Directory) {
        Assert-MapleCondition (Test-Path -LiteralPath $stateFile -PathType Leaf) '安装目录已经存在，未覆盖。'
        foreach ($path in @($stateFile,(Get-MapleStatePath $Observer),(Get-MapleStatePath 'authorized_keys'))) { Assert-MaplePlain $path }
        $prior = Get-Content -LiteralPath $stateFile -Raw -Encoding UTF8 | ConvertFrom-Json
        Assert-MapleCondition ($prior.ClientKey -ceq $key -and $prior.Account -ceq $account -and $prior.Reader -eq $reader -and $prior.Target -eq $target -and $prior.Schema -eq 1) '发现不同的配对，请先核对原有设置。'
        Assert-MapleCondition ((Get-MapleHash $Config) -ceq $prior.ConfigHash -and (Get-MapleHash (Get-MapleStatePath $Observer)) -ceq $prior.ObserverHash) '已有安装发生变化，请核对。'
        Test-MapleEffective $Config $target $reader $account $Directory
        Assert-MapleCondition ((Get-Service sshd).Status -eq 'Running') '原安装的 sshd 未运行，请检查服务状态。'
        $line = 'restrict,from="' + $reader + '" ' + $key
        Assert-MapleCondition ([IO.File]::ReadAllText((Get-MapleStatePath 'authorized_keys')).Trim() -ceq $line) '原授权公钥或地址发生变化，请先核对。'
        Update-MapleObserver $prior $Pair $exe $runtime
        Write-MapleReceipt $prior
        return
    }
    $service = Get-Service -Name sshd -ErrorAction SilentlyContinue
    if ($service) {
        Assert-MapleCondition ($service.Status -eq 'Stopped' -and $service.StartType -ne 'Automatic') '已有 SSH 服务运行或已配置自启，未作更改。请保留原有服务并告知 Codex。'
    }
    Assert-MapleCondition (-not (Get-NetFirewallRule -Name $Firewall -ErrorAction SilentlyContinue)) '已有同名防火墙规则，未覆盖。'
    Assert-MapleCondition (-not (Get-NetTCPConnection -State Listen -LocalPort 22 -ErrorAction SilentlyContinue)) '已有程序使用 SSH 端口，未修改。'
    $hasConfig = Test-Path -LiteralPath $Config -PathType Leaf
    if ($hasConfig) {
        $default = Join-Path $OpenSSH 'sshd_config_default'
        Assert-MapleCondition ((Test-Path -LiteralPath $default) -and (Get-MapleDirectives $Config) -eq (Get-MapleDirectives $default)) '发现已有 SSH 自定义配置，未覆盖。'
    }
    $oldRule = Get-NetFirewallRule -Name $Standard -ErrorAction SilentlyContinue
    $wasEnabled = ($null -ne $oldRule -and [string]$oldRule.Enabled -eq 'True')
    $startup = if ($service) { $service.StartType.ToString() } else { 'Manual' }
    Write-Host "将为本地账号 $account 启用 Windows OpenSSH 服务，在 $target 监听端口 22，并设置自动启动。"
    Write-Host "仅接受来自 $reader 的指定公钥。仅运行 MapleAP 只读查询，画面须在游戏端单独授权，禁止密码登录、终端和转发。"
    Write-Host '如缺少服务端组件，将从 Windows 可选功能安装。此操作会配置定向防火墙规则。'
    if ($runtime) { Write-Host "启动日志目录 $runtime" }
    else { Write-Host '没找到主程序目录，只有巡航观测数据可供读取。可取消并将解压目录移到 MSAP.exe 旁。' }
    if ((Read-Host '请核实这是运行 MapleAP 的账号。输入 Y 继续，直接回车取消') -ne 'y') {
        Write-Host '已取消。'
        return
    }
    if (-not $service) {
        $capability = Get-WindowsCapability -Online -Name 'OpenSSH.Server~~~~0.0.1.0'
        if ($capability.State -ne 'Installed') {
            $installed = Add-WindowsCapability -Online -Name $capability.Name
            Assert-MapleCondition (-not $installed.RestartNeeded) '系统要求重启，重启后请再运行安装工具。'
        }
    }
    $current = Get-CimInstance -ClassName Win32_Service -Filter "Name='sshd'"
    Assert-MapleCondition ($null -ne $current -and $current.State -eq 'Stopped') '请核对 Windows 自带 SSH 服务，当前状态无法安全配置。'
    $servicePath = [Environment]::ExpandEnvironmentVariables($current.PathName.Trim('"'))
    Assert-MapleCondition ($servicePath -eq (Join-Path $OpenSSH 'sshd.exe')) '此 SSH 服务不是 Windows 自带的默认入口，未覆盖。'
    Assert-MapleCondition ($hasConfig -or -not (Test-Path -LiteralPath $Config)) '出现新的 SSH 配置，请重新检查。'
    if (-not (Test-Path -LiteralPath $SshRoot)) { $null = New-Item -Path $SshRoot -ItemType Directory }
    Assert-MaplePlain $SshRoot
    $null = New-Item -Path $Directory -ItemType Directory
    Set-MapleAdminAccess $Directory
    $state = [ordered]@{
        Schema=1; Account=$account; Target=$target; Reader=$reader; Startup=$startup; StandardEnabled=$wasEnabled
        HadConfig=$hasConfig; ClientKey=$key; ObserverHash=$Pair.observer_sha256; ConfigHash=''
    }
    try {
        if ($hasConfig) { [IO.File]::WriteAllBytes((Get-MapleStatePath 'original.config'), [IO.File]::ReadAllBytes($Config)) }
        $program = Get-MapleStatePath $Observer
        [IO.File]::Copy($exe,$program,$false)
        Set-MapleAdminAccess $program
        Assert-MapleCondition ((Get-MapleHash $program) -ceq $Pair.observer_sha256) '安装副本校验失败。'
        $publicFile = Get-MapleStatePath 'authorized_keys'
        Write-MapleText $publicFile ('restrict,from="' + $reader + '" ' + $key + [Environment]::NewLine)
        Set-MapleAdminAccess $publicFile
        $generator = Join-Path $OpenSSH 'ssh-keygen.exe'
        & $generator -lf $publicFile
        Assert-MapleCondition ($LASTEXITCODE -eq 0) '公钥校验失败。'
        $hostIdentity = Get-MapleStatePath 'host_ed25519'
        $keyProcess = Start-Process -FilePath $generator -ArgumentList @('-q','-t','ed25519','-N','""','-C','MapleAP-SSH','-f',$hostIdentity) -WindowStyle Hidden -Wait -PassThru
        Assert-MapleCondition ($keyProcess.ExitCode -eq 0) '无法生成这台电脑的 SSH 主机密钥。'
        Set-MapleAdminAccess $hostIdentity
        $sourceInfo = [ordered]@{schema=1;root=$runtime;observations=$env:MAPLEAP_TELEMETRY_DIR}
        Write-MapleText (Get-MapleStatePath 'source.json') ($sourceInfo | ConvertTo-Json)
        $stage = Get-MapleStatePath 'stage.config'
        Write-MapleText $stage $text
        Test-MapleEffective $stage $target $reader $account $Directory
        $state.ConfigHash = Get-MapleHash $stage
        Write-MapleText $stateFile ($state | ConvertTo-Json)
        if (Get-NetFirewallRule -Name $Standard -ErrorAction SilentlyContinue) {
            Disable-NetFirewallRule -Name $Standard
        }
        Write-MapleText $Config $text
        if (-not $hasConfig) { Set-MapleAdminAccess $Config }
        Test-MapleEffective $Config $target $reader $account $Directory
        $null = New-NetFirewallRule -Name $Firewall -DisplayName 'MapleAP read-only SSH' -Profile Any -Direction Inbound -Action Allow -Protocol TCP -LocalPort 22 -LocalAddress $target -RemoteAddress $reader -Program $servicePath
        $addresses = Get-NetFirewallRule -Name $Firewall -PolicyStore ActiveStore | Get-NetFirewallAddressFilter
        Assert-MapleCondition (($addresses.RemoteAddress -join ',') -eq $reader -and ($addresses.LocalAddress -join ',') -eq $target) '防火墙地址核对失败。'
        Set-Service -Name sshd -StartupType Automatic
        Start-Service -Name sshd
        $listeners = @()
        for ($i=0; $i -lt 12; $i++) {
            $running = Get-CimInstance -ClassName Win32_Service -Filter "Name='sshd'"
            $listeners = @(Get-NetTCPConnection -State Listen -LocalPort 22 -OwningProcess $running.ProcessId -ErrorAction SilentlyContinue)
            if ($listeners.Count -gt 0) { break }
            Start-Sleep -Milliseconds 250
        }
        Assert-MapleCondition ($listeners.Count -eq 1 -and $listeners[0].LocalAddress -eq $target) '服务未在预期地址就绪。'
        Write-MapleReceipt $state
    } catch {
        $failure = $_
        Write-Warning '安装未完成，正在恢复 SSH 设置。'
        Restore-MapleService $state
        throw $failure
    }
}

function Remove-MapleService {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = [Security.Principal.WindowsPrincipal]::new($identity)
    Assert-MapleCondition $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator) '请右键选择以管理员身份运行。'
    foreach ($p in @($DataRoot,$SshRoot,$Directory,$Config)) { Assert-MaplePlain $p }
    $file = Get-MapleStatePath 'state.json'
    Assert-MapleCondition (Test-Path -LiteralPath $file -PathType Leaf) '没有找到本工具保存的 SSH 配置。'
    Assert-MaplePlain $file
    $state = Get-Content -LiteralPath $file -Encoding UTF8 -Raw | ConvertFrom-Json
    Assert-MapleCondition ($state.Schema -eq 1 -and $state.ConfigHash -eq (Get-MapleHash $Config)) '当前 SSH 配置已被修改，未自动还原。'
    if ($state.HadConfig) {
        $backup = Get-MapleStatePath 'original.config'
        Assert-MaplePlain $backup
        Assert-MapleCondition (Test-Path -LiteralPath $backup -PathType Leaf) '缺少原始配置备份。'
    }
    if ((Read-Host '停止 MapleAP 专用 SSH，撤销配对和防火墙规则，保留 Windows 可选组件。输入 Y 确认') -eq 'y') {
        Restore-MapleService $state
    }
}
function Test-MaplePackage($Pair) {
    $null = Read-MaplePublic $Pair.public_key
    $null = New-MapleConfig $Pair.host $Pair.reader 'test-account' $Directory
    Assert-MapleCondition ($Pair.schema -eq 1) '配对文件版本无效。'
    Assert-MapleCondition ((Get-MapleHash (Join-Path $PSScriptRoot $Observer)) -ceq $Pair.observer_sha256) '只读程序校验未通过。'
    Write-Host 'MapleAP 只读 SSH 包校验通过。'
}
if ($Action -eq 'Remove') {
    Remove-MapleService
} else {
    $connection = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'MapleAP-SSH-Pair.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    Test-MaplePackage $connection
    if ($Action -eq 'Install') { Install-MapleService $connection }
}
