#define MyAppName "VoxCue 声轴"
#define MyAppVersion "0.2.3"
#define MyAppPublisher "sisuiixingkong"
#define MyAppURL "https://github.com/sisuiixingkong/VoxCue"
#define MyAppExeName "VoxCue.exe"

[Setup]
AppId={{8F6A2E9C-4B31-4D7E-9A15-2C7E8B5F1042}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
DefaultDirName={code:GetDefaultInstallDir}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
DisableDirPage=no
AllowNoIcons=yes
LicenseFile=..\LICENSE
OutputDir=..\release
OutputBaseFilename=VoxCue-v{#MyAppVersion}-win-x64-setup
SetupIconFile=..\assets\VoxCue.ico
UninstallDisplayIcon={app}\resources\app\assets\VoxCue.ico
UninstallDisplayName={#MyAppName}
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes
VersionInfoVersion=0.2.3.0
VersionInfoProductName=VoxCue 声轴
VersionInfoDescription=VoxCue 声轴 - 本地开源中英日三语 AI 智能打轴软件

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
CreateDesktopIconLabel=创建桌面快捷方式 (Create a desktop shortcut)
LaunchAppLabel=启动 {#MyAppName} (Launch {#MyAppName})

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIconLabel}"; GroupDescription: "快捷方式 (Shortcuts):"; Flags: checkedonce

[Files]
Source: "..\release\VoxCue-v0.2.3-win-x64\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\resources\app\assets\VoxCue.ico"
Name: "{group}\卸载 {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\resources\app\assets\VoxCue.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchAppLabel}"; Flags: nowait postinstall skipifsilent shellexec

[Code]
function GetDefaultInstallDir(Param: String): String;
begin
  if DirExists('D:\') then
    Result := 'D:\VoxCue'
  else if DirExists('E:\') then
    Result := 'E:\VoxCue'
  else
    Result := ExpandConstant('{autopf}\VoxCue');
end;