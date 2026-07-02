; Inno Setup script for the Hodgkin-Huxley Simulator
; Wraps the PyInstaller one-folder build (dist\HH-Simulator) into a
; single Setup.exe that installs the app with shortcuts and an uninstaller.

#define MyAppName "Hodgkin-Huxley Simulator"
#define MyAppIconName "hhsimulator"
#define MyAppShortName "HH-Simulator"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "Nicholas Johnson"
#define MyAppURL "https://github.com/nej296/Hodgkin-Huxley-Simulator"
#define MyAppExeName "HH-Simulator.exe"

[Setup]
AppId={{B7F3A2E1-4C9D-4E6A-9F2B-8D1C5A0E7F34}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
; Install per-user so no administrator prompt is required.
PrivilegesRequired=lowest
DefaultDirName={autopf}\{#MyAppShortName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
OutputDir=installer
OutputBaseFilename=HH-Simulator-Setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
SetupIconFile=app_icon.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
; Embed publisher/version metadata into Setup.exe itself.
VersionInfoVersion={#MyAppVersion}
VersionInfoCompany={#MyAppPublisher}
VersionInfoProductName={#MyAppName}
VersionInfoDescription={#MyAppName} Setup
; Code signing (optional): when a signing tool named "signtool" is registered
; via ISCC /Ssigntool=... the compiler signs the installer and its uninstaller.
; See docs/BUILDING.md. Left commented so unsigned local builds still work.
; SignTool=signtool
; SignedUninstaller=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; Bundle the entire PyInstaller output folder (exe + _internal dependencies).
Source: "dist\HH-Simulator\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; Stable icon file so shortcuts reference the emblem explicitly.
Source: "app_icon.ico"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppIconName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\app_icon.ico"
Name: "{group}\Uninstall {#MyAppIconName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppIconName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\app_icon.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
