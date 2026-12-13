#ifndef PayloadDir
  #define PayloadDir "..\..\dist\jumpbot"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\installer"
#endif
#ifndef AppVersion
  #define AppVersion "2.0.0-official"
#endif
#ifndef AppVersionInfo
  #define AppVersionInfo "2.0.0.0"
#endif
#if AppVersion == "2.0.0-official"
  #define ReleaseLabel AppVersion + " · 重大更新"
#else
  #define ReleaseLabel AppVersion
#endif
#ifndef AppFlavor
  #define AppFlavor "full"
#endif
#define FullId "{{8F3A2C41-7B5E-4D19-9C6A-2E48D1F0B7A3}"
#define PortableId "{{B5B2F778-6F4B-4B39-A24D-707780C50259}"
#define PreviewGuid "{AA105DEB-419A-4E5B-A840-4F7E2332A61C}"
#define UninstallKey(str Id) 'Software\Microsoft\Windows\CurrentVersion\Uninstall\' + Id + '_is1'
#if AppFlavor == "offline"
  #define AppTitle "跳一跳控制台"
  #define AppSubdir "jumpbot-offline-preview"
  #define AppIdentity "{" + PreviewGuid
#elif AppFlavor == "portable"
  #define AppTitle "跳一跳自动脚本（兼容轻量版）"
  #define AppSubdir "jumpbot-portable"
  #define AppIdentity PortableId
  #define OtherId FullId
#else
  #define AppTitle "跳一跳自动脚本"
  #define AppSubdir "jumpbot"
  #define AppIdentity FullId
  #define OtherId PortableId
#endif
#define InstallKey UninstallKey(AppIdentity)

[Setup]
AppName={#AppTitle}
AppVersion={#AppVersion}
AppPublisher=chadqian2012-sudo
VersionInfoVersion={#AppVersionInfo}
PrivilegesRequired=lowest
OutputDir={#OutputDir}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SetupIconFile=..\..\desktop\ui\JumpBot-Interval.ico

[Languages]
Name: "chinese"; MessagesFile: "ChineseSimplified.isl"

#if AppFlavor != "offline"
[Code]
const
  IdentityValue = 'JumpBot Install Files';

function RegisteredAt(Root: Integer; Key, Dir: String): Boolean;
var
  Path: String;
begin
  Result := RegQueryStringValue(Root, Key, 'Inno Setup: App Path', Path) and
    (CompareText(AddBackslash(Path), Dir) = 0);
end;

function SharedDirectory(Root: Integer; Dir: String): Boolean;
var
  OtherRoot: Integer;
  OtherKey: String;
begin
  if Root = HKCU64 then OtherRoot := HKLM64 else OtherRoot := HKCU64;
  OtherKey := ExpandConstant('{#UninstallKey(OtherId)}');
  Result := RegisteredAt(OtherRoot, ExpandConstant('{#InstallKey}'), Dir) or
    RegisteredAt(HKCU64, OtherKey, Dir) or RegisteredAt(HKLM64, OtherKey, Dir) or
    RegisteredAt(HKCU64, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#PreviewGuid}_is1', Dir);
end;

// Bind this registration to the native uninstall pair and the version file
// actually written by this install. A ZIP alone has no such receipt.
function InstallIdentity(Exe, Version: String): String;
begin
  Result := '{#AppFlavor}/' + Version + '/' + GetSHA256OfFile(Exe) +
    GetSHA256OfFile(ChangeFileExt(Exe, '.dat')) +
    GetSHA256OfFile(AddBackslash(ExtractFileDir(Exe)) + 'source-version.json');
end;

function OwnInstallation(Root: Integer; Dir, Version: String; var Exe: String): Boolean;
var
  Key, Name, Identity, RegisteredDir, RegisteredVersion: String;
#ifndef UninstallEntry
  Raw: AnsiString;
  Meta: String;
#endif
begin
  Result := False;
  Key := ExpandConstant('{#InstallKey}');
  if not RegQueryStringValue(Root, Key, 'Inno Setup: App Path', RegisteredDir) or
     not RegQueryStringValue(Root, Key, 'DisplayVersion', RegisteredVersion) or
     (Version <> RegisteredVersion) or
     not RegQueryStringValue(Root, Key, 'UninstallString', Exe) then Exit;
  RegisteredDir := AddBackslash(RegisteredDir);
  if ((Dir <> '') and (CompareText(Dir, RegisteredDir) <> 0)) or
     SharedDirectory(Root, RegisteredDir) then Exit;
  Exe := RemoveQuotes(Exe);
  Name := ExtractFileName(Exe);
  if (CompareText(RegisteredDir + Name, Exe) <> 0) or (CompareText(ExpandFileName(Exe), Exe) <> 0) or
     (Length(Name) <> 12) or
     (CompareText(Name, Format('unins%.3d.exe', [StrToIntDef(Copy(Name, 6, 3), -1)])) <> 0) or
     not FileExists(Exe) or not FileExists(ChangeFileExt(Exe, '.dat')) or
     not FileExists(RegisteredDir + 'source-version.json') then Exit;
  if RegQueryStringValue(Root, Key, IdentityValue, Identity) then begin
    Result := Identity = InstallIdentity(Exe, Version);
    Exit;
  end;
#ifndef UninstallEntry
  // 1.x predates receipts. Check both its Inno application ID and its manifest.
  if (Pos('1.', Version) <> 1) or
     not LoadStringFromFile(ChangeFileExt(Exe, '.dat'), Raw) or
     (Pos(ExpandConstant('{#AppIdentity}'), Uppercase(String(Copy(Raw, 1, 256)))) = 0) or
     not LoadStringFromFile(RegisteredDir + 'source-version.json', Raw) then Exit;
  Meta := String(Raw);
  StringChangeEx(Meta, ' ', '', True);
  Result := (Pos('"flavor":"{#AppFlavor}"', Meta) > 0) and
    (Pos('"version":"' + Version + '"', Meta) > 0);
#endif
end;
#endif

#ifdef UninstallEntry
[Setup]
AppVerName=卸载 {#AppTitle} {#AppVersion}
VersionInfoDescription={#AppTitle} 卸载入口
OutputBaseFilename=jumpbot-uninstall-{#AppVersion}-{#AppFlavor}
CreateAppDir=no
Uninstallable=no
DisableWelcomePage=yes
DisableReadyPage=yes
DisableFinishedPage=yes

[Messages]
SetupAppTitle=卸载
SetupWindowTitle=卸载 %1
WizardInstalling=正在打开卸载向导
InstallingLabel=由该版本安装时创建的卸载程序接管，请稍候。

[Code]
var
  NativeUninstaller: String;

function InitializeSetup: Boolean;
var
  Machine: String;
  UserFound, MachineFound: Boolean;
begin
  UserFound := OwnInstallation(HKCU64, '', '{#AppVersion}', NativeUninstaller);
  MachineFound := OwnInstallation(HKLM64, '', '{#AppVersion}', Machine);
  Result := UserFound <> MachineFound;
  if Result then begin
    if MachineFound then NativeUninstaller := Machine;
  end else if not WizardSilent then
    MsgBox('无法唯一匹配 {#AppTitle} {#AppVersion} 的安装记录。' + #13#10 +
      '请在 Windows 的“已安装的应用”中选择要卸载的版本。免安装目录不会被删除。',
      mbInformation, MB_OK);
end;

procedure CurStepChanged(Step: TSetupStep);
var
  Args: String;
  ExitCode: Integer;
begin
  if Step <> ssInstall then Exit;
  if WizardSilent then Args := '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART';
  if not ShellExec('', NativeUninstaller, Args, ExtractFileDir(NativeUninstaller),
     SW_SHOWNORMAL, ewWaitUntilTerminated, ExitCode) or (ExitCode <> 0) then
    RaiseException('卸载未完成。请查看 Windows 的“已安装的应用”。');
end;

#else
[Setup]
AppId={#AppIdentity}
AppVerName={#AppTitle} {#ReleaseLabel}
#if AppFlavor != "offline"
AppPublisherURL=https://github.com/chadqian2012-sudo/jumpbot
AppSupportURL=https://github.com/chadqian2012-sudo/jumpbot
#endif
VersionInfoDescription={#AppTitle} 安装程序
DefaultDirName={localappdata}\Programs\{#AppSubdir}
#if AppFlavor == "offline"
DefaultGroupName=JumpBot
#else
DefaultGroupName={#AppTitle}
#endif
#if AppFlavor == "offline"
DisableProgramGroupPage=no
DisableDirPage=no
DisableWelcomePage=no
#else
DisableProgramGroupPage=yes
PrivilegesRequiredOverridesAllowed=dialog
#endif
OutputBaseFilename=jumpbot-setup-{#AppVersion}-{#AppFlavor}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
#if AppFlavor == "offline"
WizardImageFile=wizard-brand.png
#endif
WizardSmallImageFile=..\..\desktop\ui\JumpBot-Interval.bmp
UninstallDisplayName={#AppTitle}
UninstallDisplayIcon={app}\jumpbot-desktop.exe
SetupLogging=yes
AllowNoIcons=yes

#if AppFlavor == "offline"
[LangOptions]
DialogFontName=Microsoft YaHei UI
WelcomeFontName=Microsoft YaHei UI
WelcomeFontSize=18

[Types]
Name: "all"; Description: "自动选择（推荐）"
Name: "cpu"; Description: "仅 CPU"
Name: "custom"; Description: "自定义"; Flags: iscustom

[Components]
Name: "core"; Description: "主程序与运行库（必选）"; Types: all cpu custom; Flags: fixed
Name: "cuda"; Description: "CUDA（NVIDIA）"; Types: all
Name: "opencl"; Description: "OpenCL（Intel、AMD、NVIDIA）"; Types: all

[Messages]
WelcomeLabel1=[name]
WelcomeLabel2=选择安装位置和加速方式。%n所需组件已随安装包提供。
ClickNext=
ButtonNext=下一步(&N)
ButtonBack=上一步(&B)
WizardSelectDir=安装位置
SelectDirDesc=选择程序的安装文件夹。
SelectDirLabel3=安装文件夹
SelectDirBrowseLabel=首次安装请选择空文件夹，升级请沿用原目录。
WizardSelectComponents=加速方式
SelectComponentsDesc=按这台电脑的硬件选择。
SelectComponentsLabel2=默认启用可用的显卡加速，没有兼容显卡时使用 CPU。
WizardSelectTasks=快捷方式
SelectTasksDesc=选择从哪里打开控制台。
SelectTasksLabel2=
WizardReady=确认安装
ReadyLabel1=请确认以下设置。
ReadyLabel2a=
ReadyLabel2b=
ReadyMemoTasks=快捷方式
FinishedHeadingLabel=安装完成
FinishedLabel=[name]已就绪。
FinishedLabelNoIcons=[name]已就绪。
ClickFinish=

[INI]
Filename: "{app}\.jumpbot-offline-preview.ini"; Section: "Install"; Key: "Channel"; String: "offline-preview"

[InstallDelete]
Type: files; Name: "{group}\NVIDIA CUDA 模式.lnk"; Check: not WizardIsComponentSelected('cuda') and OwnGpuLink('NVIDIA CUDA 模式', '--backend cuda --max-jumps 0 --daemon')
Type: files; Name: "{group}\OpenCL 模式.lnk"; Check: not WizardIsComponentSelected('opencl') and OwnGpuLink('OpenCL 模式', '--backend opencl --max-jumps 0 --daemon')
Type: files; Name: "{autodesktop}\跳一跳控制台（离线测试版）.lnk"; Check: (not WizardIsTaskSelected('desktopicon') or DesktopNameFree) and DesktopPointsToConsole('跳一跳控制台（离线测试版）')
Type: files; Name: "{autodesktop}\JumpBot 控制台.lnk"; Check: not WizardIsTaskSelected('desktopicon') and DesktopPointsToConsole('JumpBot 控制台')
#endif

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; Flags: checkedonce

[Files]
; A v1.3 uninstall log can remove config.json. Restore saved user bytes first.
Source: "{app}\config.jumpbot-preserved.json"; DestDir: "{app}"; DestName: "config.json"; Flags: external skipifsourcedoesntexist onlyifdoesntexist uninsneveruninstall
; At install time, preserve digit templates harvested with v1.3.
Source: "{app}\_internal\templates\*.png"; DestDir: "{app}\templates"; Flags: external recursesubdirs skipifsourcedoesntexist onlyifdoesntexist uninsneveruninstall
#include PayloadFiles
#if AppFlavor == "offline"
Source: "{#PayloadDir}\{#CvDll}"; DestDir: "{app}"; Hash: "{#CvHash}"; Flags: ignoreversion; Check: not UseLocalOpenCV; BeforeInstall: Log('OpenCV file entry: bundled')
Source: "{code:VerifiedOpenCVFile}"; DestDir: "{app}"; DestName: "{#CvDll}"; ExternalSize: {#CvSize}; Hash: "{#CvHash}"; Flags: external ignoreversion; Check: UseLocalOpenCV; BeforeInstall: Log('OpenCV file entry: local')
#endif

[Icons]
#define Shortcut(str Path, str Launch, str Select = "") \
  'Name: "' + Path + '"; ' + Launch + Select + "; AfterInstall: RememberCreatedLink('" + Path + ".lnk')"
#define MenuShortcut(str Name, str Target, str Args = "", str Comment = "", str Select = "") \
  Shortcut("{group}\" + Name, 'Filename: "' + Target + '"; Parameters: "' + Args + '"; WorkingDir: "{app}"; Comment: "' + Comment + '"', Select)

#if AppFlavor == "offline"
#emit MenuShortcut("NVIDIA CUDA 模式", "{app}\jumpbot.exe", "--backend cuda --max-jumps 0 --daemon", "", "; Components: cuda")
#emit MenuShortcut("OpenCL 模式", "{app}\jumpbot.exe", "--backend opencl --max-jumps 0 --daemon", "", "; Components: opencl")
#endif
#emit MenuShortcut("跳一跳控制台", "{app}\jumpbot-desktop.exe")
#emit MenuShortcut("跳一跳自动脚本（长跑）", "{app}\jumpbot.exe", "--max-jumps 0 --daemon", "不限跳数，掉窗口自动等回来；F8 停止")
#emit MenuShortcut("自检（不碰游戏）", "{app}\jumpbot.exe", "--selftest", "检查依赖 / 模板 / GPU 后端，不发送任何输入")
#emit MenuShortcut("纯 CPU 模式", "{app}\jumpbot.exe", "--backend simd --no-cuda --no-opencl --max-jumps 0 --daemon")
#emit MenuShortcut("只识别不发输入（安全演示）", "{app}\jumpbot.exe", "--dry-run --samples 3")
#emit MenuShortcut("配置文件夹", "{app}")
#emit MenuShortcut("卸载 跳一跳自动脚本", "{uninstallexe}")
#if AppFlavor == "offline"
#emit Shortcut("{autodesktop}\JumpBot 控制台", 'Filename: "{app}\jumpbot-desktop.exe"; WorkingDir: "{app}"', "; Tasks: desktopicon; Check: DesktopNameFree")
#else
#emit Shortcut("{autodesktop}\" + AppTitle, 'Filename: "{app}\jumpbot-desktop.exe"; WorkingDir: "{app}"', "; Tasks: desktopicon")
#endif

[Run]
Filename: "{app}\run.exe"; Parameters: "--finish-config-restore"; Flags: runhidden
Filename: "{app}\jumpbot.exe"; Parameters: "--selftest"; Description: "运行自检（推荐，验证依赖与 GPU 后端）"; Flags: postinstall nowait skipifsilent
Filename: "{app}\jumpbot-desktop.exe"; Description: "打开桌面控制台"; Flags: postinstall nowait skipifsilent unchecked

[UninstallRun]
Filename: "{app}\run.exe"; Parameters: "--preserve-uninstall-config"; Flags: runhidden; RunOnceId: "PreserveJumpBotConfig"

#if AppFlavor == "offline"
[UninstallDelete]
Type: filesandordirs; Name: "{app}\logs"
Type: filesandordirs; Name: "{app}\debug"
#endif

[Code]
// The script's FindFirst/FindNext helpers conflate errors with an empty
// directory or the end of a listing. Only accept a completed enumeration.
type
  TDirectoryState = (available, occupied, unreadable);
  TFindDataW = record
    Attributes: DWORD;
    CreationTime, AccessTime, WriteTime: TFileTime;
    SizeHigh, SizeLow, Reserved0, Reserved1: DWORD;
    Name: array[0..259] of Char;
    AlternateName: array[0..13] of Char;
  end;

function FindFirstFileW(Pattern: String; var Data: TFindDataW): THandle;
  external 'FindFirstFileW@kernel32.dll stdcall';
function FindNextFileW(Search: THandle; var Data: TFindDataW): Boolean;
  external 'FindNextFileW@kernel32.dll stdcall';
function CloseSearch(Search: THandle): Boolean;
  external 'FindClose@kernel32.dll stdcall';

function DirectoryState(Dir: String): TDirectoryState;
var
  Item: TFindDataW;
  Search: THandle;
  Name: String;
  I: Integer;
begin
  Result := unreadable;
  Search := FindFirstFileW(AddBackslash(Dir) + '*', Item);
  if Search = THandle(-1) then begin
    case DLLGetLastError of
      2, 3: Result := available; // No files, or the directory does not exist.
    end;
    Exit;
  end;
  try
    repeat
      Name := '';
      for I := 0 to 259 do begin
        if Item.Name[I] = #0 then Break;
        Name := Name + Item.Name[I];
      end;
      Name := Lowercase(Name);
      if (Name = '.') or (Name = '..') then Continue;
#if AppFlavor != "offline"
      if (Item.Attributes and $410) = $10 then begin
        if (Name = 'templates') or (Name = 'logs') or (Name = 'debug') then Continue;
        if Name = '_internal' then begin
          Result := DirectoryState(AddBackslash(Dir) + Name);
          if Result <> available then Exit;
          Continue;
        end;
      end else if ((Item.Attributes and $410) = 0) and
        ((Name = 'config.json') or (Name = 'config.jumpbot-preserved.json') or
         (Name = 'ui-state.json')) then Continue;
#endif
      Result := occupied;
      Exit;
    until not FindNextFileW(Search, Item);
    if DLLGetLastError = 18 then Result := available // ERROR_NO_MORE_FILES
    else Result := unreadable;
  finally
    CloseSearch(Search);
  end;
end;

#if AppFlavor != "offline"
var
  ExistingDir, OldVersion: String;
  Incremental: Boolean;

function InitializeSetup: Boolean;
var
  Key, Action, Mode, Note: String;
  OldNumber, NewNumber: Int64;
  Direction, Choice: Integer;
begin
  Result := True;
  Key := ExpandConstant('{#InstallKey}');
  if not RegQueryStringValue(HKA, Key, 'Inno Setup: App Path', ExistingDir) then Exit;
  if not RegQueryStringValue(HKA, Key, 'DisplayVersion', OldVersion) then
    OldVersion := '未知版本';
  Action := '更换版本';
  if CompareText(OldVersion, '{#AppVersion}') = 0 then Action := '修复'
  else if StrToVersion(Copy(OldVersion, 1, Pos('-', OldVersion + '-') - 1), OldNumber)
      and StrToVersion('{#AppVersionInfo}', NewNumber) then begin
    Direction := ComparePackedVersion(NewNumber, OldNumber);
    if Direction > 0 then Action := '升级'
    else if Direction < 0 then Action := '降级'
    else if Pos('-official', '{#AppVersion}') > 0 then Action := '升级'
    else if Pos('-official', OldVersion) > 0 then Action := '降级';
  end;
  if WizardSilent then begin
    Mode := Lowercase(ExpandConstant('{param:UPDATE|}'));
    if (Mode = '') and (Action <> '降级') then Mode := 'incremental';
    Result := (Mode = 'full') or (Mode = 'incremental');
    if not Result then Log('Specify /UPDATE=incremental or /UPDATE=full to confirm a silent downgrade.');
    Incremental := Mode = 'incremental';
  end else begin
    if not FileExists(AddBackslash(ExistingDir) + 'jumpbot.exe') then
      Note := '（原目录缺少主程序，将补齐）';
    Choice := TaskDialogMsgBox('是否' + Action + ' {#AppTitle}？',
      '已登记版本 ' + OldVersion + Note + #13#10 + '目标版本 {#ReleaseLabel}' + #13#10 +
      ExistingDir + #13#10#13#10 + '两种方式都保留已有设置和模板。其他目录中的免安装副本不变。',
      mbConfirmation, MB_YESNOCANCEL, ['增量更新（推荐）' + #10 + '只补齐缺失或内容不同的程序文件。',
       '全量更新' + #10 + '重新写入所有程序文件。', '取消'], 0);
    Result := (Choice = IDYES) or (Choice = IDNO);
    Incremental := Choice = IDYES;
  end;
  if Result then Log(Action + ' ' + OldVersion + ' -> {#AppVersion}');
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Root: Integer;
  Dir, Exe: String;
begin
  Dir := AddBackslash(WizardDirValue);
  if IsAdminInstallMode then Root := HKLM64 else Root := HKCU64;
  if (ExistingDir <> '') and (CompareText(Dir, AddBackslash(ExistingDir)) <> 0) then
    Result := '请沿用原安装目录 ' + ExistingDir + '。如需换目录，请先卸载原版。'
  else case DirectoryState(Dir) of
    unreadable:
      Result := '无法完整读取安装目录，已停止安装。请检查文件夹权限和磁盘是否可用。';
    available:
      if SharedDirectory(Root, Dir) then
        Result := '此目录还有其他版本或账户的安装记录。请先核对 Windows 中的安装位置。';
    occupied:
      if (ExistingDir = '') or not OwnInstallation(Root, Dir, OldVersion, Exe) then
        Result := '无法确认目录中的文件属于这次安装。为避免覆盖其他副本，请先核对原安装位置。';
  end;
end;

<event('CurStepChanged')>
procedure SaveInstallIdentity(Step: TSetupStep);
begin
  if Step <> ssPostInstall then Exit;
  if not RegWriteStringValue(HKA, ExpandConstant('{#InstallKey}'), IdentityValue,
    InstallIdentity(ExpandConstant('{uninstallexe}'), '{#AppVersion}')) then
    RaiseException('保存安装记录失败。请使用 Windows 的“已安装的应用”管理本程序。');
end;

function NeedsProgramFile(Expected: String): Boolean;
var
  Path: String;
begin
  Result := True;
  if not Incremental then Exit;
  Path := ExpandConstant(CurrentFileName);
  if FileExists(Path) then Result := CompareText(GetSHA256OfFile(Path), Expected) <> 0;
end;
#endif

type
  TShortcutAction = (adoptLink, removePreviewLink, removeRegisteredLink);
const
  ShortcutValue = 'OwnedShortcuts';
var
  OwnedLinks: TStringList;

function GetFileAttributesW(Path: String): Cardinal;
  external 'GetFileAttributesW@kernel32.dll stdcall';

// Accept only an ordinary .lnk directly on this desktop or below this Programs root.
function SafeShortcut(Path: String): Boolean;
var
  Dir, Root, Desktop, Programs: String;
  Attr: Cardinal;
begin
  Result := False;
  Desktop := ExpandConstant('{autodesktop}');
  Programs := ExpandConstant('{autoprograms}');
  Dir := ExtractFileDir(Path);
  if CompareText(Dir, Desktop) = 0 then Root := Desktop
  else if CompareText(Copy(Path, 1, Length(AddBackslash(Programs))), AddBackslash(Programs)) = 0 then Root := Programs
  else Exit;
  if (CompareText(ExtractFileExt(Path), '.lnk') <> 0) or
     (CompareText(ExpandFileName(Path), Path) <> 0) or
     (Pos(':', Copy(Path, Length(Root) + 1, Length(Path))) <> 0) then Exit;
  Attr := GetFileAttributesW(Path);
  if (Attr and $410) <> 0 then Exit; // Missing, directory or reparse point.
  repeat
    if (GetFileAttributesW(Dir) and $400) <> 0 then Exit;
    if CompareText(Dir, Root) = 0 then Break;
    Dir := ExtractFileDir(Dir);
  until Dir = '';
  Result := Dir <> '';
end;

procedure RememberLink(Path: String);
begin
  if SafeShortcut(Path) and (OwnedLinks.IndexOf(Path) < 0) then OwnedLinks.Add(Path);
end;

procedure RememberCreatedLink(Path: String);
begin
  RememberLink(ExpandConstant(Path));
end;

function LinkPointsTo(Path, Expected, Args: String): Boolean;
var
  Shell, Folder, Item, Link: Variant;
  Target: String;
begin
  Result := False;
  if not FileExists(Path) then Exit;
  try
    Shell := CreateOleObject('Shell.Application');
    Folder := Shell.NameSpace(ExtractFileDir(Path));
    Item := Folder.ParseName(ExtractFileName(Path));
    Link := Item.GetLink;
    Target := Link.Path;
    Result := (String(Link.Arguments) = Args) and ((CompareText(Target, Expected) = 0) or
      ((Target <> '') and (CompareText(Target, GetShortName(Expected)) = 0)));
  except
    Log(GetExceptionMessage);
  end;
end;

procedure VisitLink(Path, Target, Args: String; Action: TShortcutAction);
begin
  if not SafeShortcut(Path) then Exit;
  if Action = removeRegisteredLink then begin
    if OwnedLinks.IndexOf(Path) >= 0 then begin
      if DeleteFile(Path) then Log('Removed registered shortcut: ' + Path)
      else Log('Could not remove registered shortcut: ' + Path);
    end;
    Exit;
  end;
  if Target = '' then Exit;
  if LinkPointsTo(Path, Target, Args) then begin
    if Action = removePreviewLink then DeleteFile(Path)
    else RememberLink(Path);
  end;
end;

procedure VisitMenu(Group, AppDir, Uninstaller, Components: String; Action: TShortcutAction);
var
  Worker: String;
begin
  Worker := AddBackslash(AppDir) + 'jumpbot.exe';
  VisitLink(AddBackslash(Group) + '跳一跳控制台.lnk', AddBackslash(AppDir) + 'jumpbot-desktop.exe', '', Action);
#if AppFlavor == "offline"
  if (Action <> adoptLink) or (Pos(',cuda,', Components) <> 0) then
    VisitLink(AddBackslash(Group) + 'NVIDIA CUDA 模式.lnk', Worker, '--backend cuda --max-jumps 0 --daemon', Action);
  if (Action <> adoptLink) or (Pos(',opencl,', Components) <> 0) then
    VisitLink(AddBackslash(Group) + 'OpenCL 模式.lnk', Worker, '--backend opencl --max-jumps 0 --daemon', Action);
#endif
  VisitLink(AddBackslash(Group) + '跳一跳自动脚本（长跑）.lnk', Worker, '--max-jumps 0 --daemon', Action);
  VisitLink(AddBackslash(Group) + '自检（不碰游戏）.lnk', Worker, '--selftest', Action);
  VisitLink(AddBackslash(Group) + '纯 CPU 模式.lnk', Worker, '--backend simd --no-cuda --no-opencl --max-jumps 0 --daemon', Action);
  VisitLink(AddBackslash(Group) + '只识别不发输入（安全演示）.lnk', Worker, '--dry-run --samples 3', Action);
  VisitLink(AddBackslash(Group) + '配置文件夹.lnk', AppDir, '', Action);
  VisitLink(AddBackslash(Group) + '卸载 跳一跳自动脚本.lnk', Uninstaller, '', Action);
end;

procedure VisitDesktop(AppDir: String; Action: TShortcutAction);
begin
#if AppFlavor == "offline"
  VisitLink(ExpandConstant('{autodesktop}\JumpBot 控制台.lnk'), AddBackslash(AppDir) + 'jumpbot-desktop.exe', '', Action);
  VisitLink(ExpandConstant('{autodesktop}\跳一跳控制台（离线测试版）.lnk'), AddBackslash(AppDir) + 'jumpbot-desktop.exe', '', Action);
#else
  VisitLink(ExpandConstant('{autodesktop}\{#AppTitle}.lnk'), AddBackslash(AppDir) + 'jumpbot-desktop.exe', '', Action);
#endif
end;

<event('CurStepChanged')>
procedure LoadOwnedLinks(Step: TSetupStep);
var
  Key, AppDir, Group, Cmd, Tasks, Components: String;
  NoIcons: Cardinal;
begin
  if Step <> ssInstall then Exit;
  OwnedLinks := TStringList.Create;
  Key := ExpandConstant('{#InstallKey}');
  if not RegQueryStringValue(HKA, Key, 'Inno Setup: App Path', AppDir) or
    (CompareText(AppDir, ExpandConstant('{app}')) <> 0) then Exit;
  OwnedLinks.Text := GetPreviousData(ShortcutValue, '');
  if OwnedLinks.Count <> 0 then Exit;
  // A 1.7.1 install has only its last registered group, components and tasks.
  if RegQueryStringValue(HKA, Key, 'UninstallString', Cmd) and (Copy(Cmd, 1, 1) = '"') then
    Cmd := Copy(Cmd, 2, RPos('"', Cmd) - 2)
  else Cmd := '';
  if CompareText(ExtractFileDir(Cmd), AppDir) <> 0 then Cmd := '';
  if RegQueryStringValue(HKA, Key, 'Inno Setup: Icon Group', Group) and
     (Group <> '') and not PathIsRooted(Group) and
     not (RegQueryDWordValue(HKA, Key, 'Inno Setup: No Icons', NoIcons) and (NoIcons <> 0)) then begin
    RegQueryStringValue(HKA, Key, 'Inno Setup: Selected Components', Components);
    if IsAdmin and not IsAdminInstallMode then begin
      if (not WizardNoIcons) and (CompareText(Group, WizardGroupValue) = 0) then
        VisitMenu(ExpandConstant('{group}'), AppDir, Cmd, ',' + Components + ',', adoptLink);
    end else
      VisitMenu(AddBackslash(ExpandConstant('{autoprograms}')) + Group, AppDir, Cmd,
        ',' + Components + ',', adoptLink);
  end;
  if RegQueryStringValue(HKA, Key, 'Inno Setup: Selected Tasks', Tasks) and
     (Pos(',desktopicon,', ',' + Tasks + ',') <> 0) then VisitDesktop(AppDir, adoptLink);
end;

procedure RegisterPreviousData(PreviousDataKey: Integer);
begin
  if not SetPreviousData(PreviousDataKey, ShortcutValue, OwnedLinks.Text) then
    Log('Could not save shortcut paths for silent uninstall.');
end;

procedure DeinitializeSetup;
begin
  if OwnedLinks <> nil then OwnedLinks.Free;
end;

procedure CurUninstallStepChanged(Step: TUninstallStep);
var
  I: Integer;
begin
  if (Step <> usUninstall) or not UninstallSilent then Exit;
  OwnedLinks := TStringList.Create;
  try
    OwnedLinks.Text := GetPreviousData(ShortcutValue, '');
    if IsAdmin and not IsAdminInstallMode then begin
      // HKCU supplies membership only. Never use its path as an elevated delete target.
      if OwnedLinks.Count <> 0 then begin
        VisitMenu(ExpandConstant('{group}'), '', '', '', removeRegisteredLink);
        VisitDesktop('', removeRegisteredLink);
      end;
    end else
      for I := 0 to OwnedLinks.Count - 1 do
        VisitLink(OwnedLinks[I], '', '', removeRegisteredLink);
  finally
    OwnedLinks.Free;
  end;
end;

#if AppFlavor == "offline"
var
  CvSource: TInputOptionWizardPage;
  CvFile: TInputFileWizardPage;
  CvSnapshot: String;

function OwnGpuLink(Name, Args: String): Boolean;
var
  Path: String;
begin
  Result := False;
  if WizardNoIcons then Exit;
  Path := AddBackslash(ExpandConstant('{group}')) + Name + '.lnk';
  if (OwnedLinks = nil) or not SafeShortcut(Path) then Exit;
  if OwnedLinks.IndexOf(Path) < 0 then Exit;
  Result := LinkPointsTo(Path, ExpandConstant('{app}\jumpbot.exe'), Args);
end;

function DesktopNameFree: Boolean;
var
  Base: String;
begin
  Base := ExpandConstant('{autodesktop}\JumpBot 控制台');
  // Inno replaces .pif, .url and folder shortcuts of the same name as well.
  Result := not (FileExists(Base + '.lnk') or FileExists(Base + '.pif') or
    FileExists(Base + '.url') or DirExists(Base) or DirExists(Base + '.lnk'));
end;

function DesktopPointsToConsole(Name: String): Boolean;
begin
  Result := LinkPointsTo(ExpandConstant('{autodesktop}\') + Name + '.lnk',
    ExpandConstant('{app}\jumpbot-desktop.exe'), '');
end;

#define LegacyGroup "跳一跳控制台（离线测试版）"
var
  LegacyInstallDir: String;

<event('InitializeWizard')>
procedure RenameDefaultPreviewGroup;
var
  Key, Group: String;
begin
  Key := 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#PreviewGuid}_is1';
  if not RegQueryStringValue(HKCU64, Key, 'Inno Setup: Icon Group', Group) then Exit;
  if Group <> '{#LegacyGroup}' then Exit;
  if not RegQueryStringValue(HKCU64, Key, 'Inno Setup: App Path', LegacyInstallDir) then Exit;
  if WizardForm.GroupEdit.Text = Group then WizardForm.GroupEdit.Text := 'JumpBot';
end;

<event('CurStepChanged')>
procedure CleanPreviousDefaultGroup(Step: TSetupStep);
var
  Group, AppDir: String;
  Info: TFindRec;
begin
  if Step <> ssPostInstall then Exit;
  AppDir := ExpandConstant('{app}');
  if (CompareText(LegacyInstallDir, AppDir) <> 0) or (WizardGroupValue = '{#LegacyGroup}') then Exit;
  Group := ExpandConstant('{userprograms}\{#LegacyGroup}');
  if not FindFirst(Group, Info) then Exit;
  FindClose(Info);
  if (Info.Attributes and $400) <> 0 then Exit;
  VisitMenu(Group, AppDir, ExpandConstant('{uninstallexe}'), '', removePreviewLink);
  RemoveDir(Group);
end;

function GetDriveTypeW(Root: String): Cardinal;
  external 'GetDriveTypeW@kernel32.dll stdcall';

function VerifiedOpenCVFile(Param: String): String;
begin
  Result := CvSnapshot;
end;

procedure InitializeWizard;
var
  Choice: String;
begin
  with WizardForm.WelcomeLabel1 do
    SetBounds(Left + ScaleX(14), WizardForm.WelcomePage.ClientHeight * 2 div 5,
      Width - ScaleX(14), ScaleY(34));
  with WizardForm.WelcomeLabel2 do
    SetBounds(WizardForm.WelcomeLabel1.Left, WizardForm.WelcomeLabel1.Top + ScaleY(38),
      WizardForm.WelcomeLabel1.Width, WizardForm.WelcomePage.ClientHeight div 3);
  CvSource := CreateInputOptionPage(wpSelectComponents, 'OpenCV 运行库',
    '选择图像识别使用的运行库。', '首次安装建议使用内置版本。', True, False);
  CvSource.Add('使用内置版本（推荐）');
  CvSource.Add('选择本机已有的 DLL');
  CvFile := CreateInputFilePage(CvSource.ID, '本机 OpenCV 文件',
    '选择与内置版本一致的 x64 DLL。',
    '选择 {#CvDll}，或留空使用安装目录中的同名文件。');
  CvFile.Add('OpenCV 文件', '动态链接库 (*.dll)|*.dll|所有文件 (*.*)|*.*', '.dll');
  Choice := ExpandConstant('{param:OPENCV|bundled}');
  CvSource.SelectedValueIndex := 0;
  if CompareText(Choice, 'bundled') <> 0 then
  begin
    CvSource.SelectedValueIndex := 1;
    if CompareText(Choice, 'installed') <> 0 then CvFile.Values[0] := Choice;
  end;
end;

function UseLocalOpenCV: Boolean;
begin
  Result := CvSource.SelectedValueIndex = 1;
end;

function UpdateReadyMemo(Space, NewLine, MemoUserInfoInfo, MemoDirInfo, MemoTypeInfo,
  MemoComponentsInfo, MemoGroupInfo, MemoTasksInfo: String): String;
begin
  Result := MemoDirInfo + NewLine + NewLine + MemoComponentsInfo + NewLine + Space;
  if UseLocalOpenCV then Result := Result + 'OpenCV（本机文件）'
  else Result := Result + 'OpenCV（安装包内置）';
  if MemoGroupInfo <> '' then Result := Result + NewLine + NewLine + MemoGroupInfo;
  if MemoTasksInfo <> '' then Result := Result + NewLine + NewLine + MemoTasksInfo;
end;

function ShouldSkipPage(PageID: Integer): Boolean;
begin
  Result := (PageID = wpSelectProgramGroup) or ((PageID = CvFile.ID) and not UseLocalOpenCV);
end;

function CheckLocalOpenCV(MakeSnapshot: Boolean): String;
var
  Src, ToCheck: String;
  Size: Int64;
begin
  Src := Trim(CvFile.Values[0]);
  if Src = '' then Src := AddBackslash(WizardDirValue) + '{#CvDll}';
  StringChangeEx(Src, '/', '\', True);
  if (Length(Src) < 4) or (Copy(Src, 2, 2) <> ':\') or
     (GetDriveTypeW(Copy(Src, 1, 3)) = 4) then
    Result := '请选择本地磁盘上的 DLL 文件。'
  else if not FileSize64(Src, Size) then
    Result := '找不到或无法读取所选 DLL。请检查文件路径和读取权限。'
  else if Size <> {#CvSize} then
    Result := '所选 DLL 的大小与内置 {#CvDll} 不符。'
  else
    try
      ToCheck := Src;
      if MakeSnapshot then
      begin
        ToCheck := GenerateUniqueName(ExpandConstant('{tmp}'), '.bin');
        if not CopyFile(Src, ToCheck, False) then
          RaiseException('无法复制到安装临时目录，请检查权限和剩余空间。');
      end;
      if CompareText(GetSHA256OfFile(ToCheck), '{#CvHash}') <> 0 then
        Result := '所选 DLL 的 SHA-256 与内置 {#CvDll} 不符。'
      else if MakeSnapshot then
      begin
        CvSnapshot := ToCheck;
        Log('OpenCV source: local | ' + Src);
      end;
    except
      Result := '无法准备 OpenCV 文件。' + GetExceptionMessage;
    end;
  if Result <> '' then
  begin
    Result := Result + ' 请重新选文件，或返回使用内置 OpenCV。';
    Log('OpenCV: ' + Result);
  end;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Error: String;
begin
  Result := True;
  if (CurPageID = CvFile.ID) and UseLocalOpenCV and not WizardSilent then
  begin
    Error := CheckLocalOpenCV(False);
    Result := Error = '';
    if not Result then MsgBox(Error, mbError, MB_OK);
  end;
end;

function CheckInstallDirectory: String;
var
  Dir, Previous: String;
begin
  Dir := WizardDirValue;
  if RegQueryStringValue(HKCU64, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#PreviewGuid}_is1',
      'Inno Setup: App Path', Previous) and (CompareText(RemoveBackslashUnlessRoot(Previous), RemoveBackslashUnlessRoot(Dir)) <> 0) then
  begin
    Result := '控制台已安装到 ' + Previous + '。请在原目录升级，或先卸载再更换目录。';
    Exit;
  end;
  if GetIniString('Install', 'Channel', '', AddBackslash(Dir) + '.jumpbot-offline-preview.ini') = 'offline-preview' then Exit;
  if DirectoryState(Dir) <> available then
    Result := '此文件夹已包含其他文件。请选择空文件夹，或沿用控制台原安装目录。';
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := CheckInstallDirectory;
  if Result <> '' then Exit;
  if UseLocalOpenCV then
    Result := CheckLocalOpenCV(True)
  else
    Log('OpenCV source: bundled | {#CvDll}');
end;
#endif
#endif
